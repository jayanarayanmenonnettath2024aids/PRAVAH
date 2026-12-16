# PRAVAH v5: Technical Blueprint

Team NOVACORE · FTM26-1190 · version 1.0 · 10 Dec 2026
Companion documents: [ADRs](adr/README.md) · [architecture diagram](diagrams/architecture.html) · research files `~/NLSD/research/R0–R11`

> **One line.** PRAVAH is India's open freight flow *ledger and lens*. Tier 1 (the Ledger) reconciles every official freight release into one consistent state × state × commodity × mode table each month, with uncertainty bands. Tier 2 (the Lens) downscales that table to ~780 districts with a calibrated behavioural model that must reproduce the Ledger exactly. A Bench scores both against held-out truth. Planners use the result to test corridors, terminals and tariffs before money is spent.

Evidence labels follow the research files: **[V]** verified from a primary source or our own run, **[I]** inferred, **[A]** assumption.

---

## 1. What is measured, what is modelled

| Quantity | Status | Source |
|---|---|---|
| Inter-state road goods **value** by state pair, FY23-24 | Observed [V] | DGCI&S e-way bill report, 33 × 33 |
| Road value by HS chapter × state (out/in/internal) | Observed [V] | same |
| Rail **tonnes** by state pair × HS chapter, FY24-25 | Observed [V] | DGCI&S rail tables |
| Rail tonnes by station/siding pair × chapter | Observed [V] | DGCI&S rail Table VII |
| Monthly e-way-bill value/count by state | Observed [V] | GST statistics, Apr 2018 – Oct 2026 |
| Monthly toll transactions by plaza × 6 vehicle classes | Observed, undirected; 882 of 1,360 plazas geocoded (72% of heavy-vehicle txns) [V] | IHMCL, Jan 2022 – Nov 2026; NETC Plaza Master Oct 2026 + OSM |
| Port cargo by port × commodity | Observed [V] | MoPSW Basic Port Statistics |
| Road commodity × state-pair cube | **Reconstructed** (Ledger) | 3-D Furness of the above |
| Road tonnes | **Modelled** (value density, learned jointly with rail) | Lens |
| District × district flows | **Modelled** (downscaled, banded) | Lens |
| Empty running | **Bounded**, not measured | Lens + Corridor Imbalance Index |

This table goes on slide 2 of the pitch and in the app's "About the numbers" panel.

---

## 2. Module map

```
pravah/
  src/pravah/
    data/        fetch + parse + reconcile, one module per source (dgcis, gst, ihmcl, mopsw, iwai, cea, sachet, ulip_sim)
    zones.py     state/district keys, crosswalks, centroids, distance/cost skims
    ledger/      Tier 1: margins, IPF, OT allocation, Monte Carlo, monthly roll-forward
    lens/        Tier 2: generation priors, seed model, Sinkhorn layer, mode/chain logit, vehicles, assignment, likelihood, fit
    bench/       held-out tests, metrics (CPC, GEH, SRMSE, coverage), TAG-style report
    scenario/    levers, scenario runner, policy gradients, MILP portfolio, value-of-data planner
    api/         FastAPI (REST), FastMCP (analyst tools), run console endpoints
    experiments/ reproducible research scripts (rail_recovery, road_cube, ...)
  app/           React + TS frontend (MapLibre + deck.gl), see ~/NLSD/ui/UI_CONCEPT.md
  docs/          blueprint, ADRs, diagrams, data cards, model card
  outputs/       run artefacts (git-ignored; DVC-tracked)
```

Done today [V]: `data/dgcis.py` (road matrix and chapter margins, rail Table V), `zones.py`, `models/distribution.py` (gravity, 3-D Furness, metrics), `experiments/rail_recovery.py`, `experiments/road_cube.py`. Next: move `models/distribution.py` into `ledger/ipf.py` and `lens/seed.py` as they grow.

---

## 3. Data layer (ADR-0004, ADR-0005)

### 3.1 Canonical tables (Parquet, DuckDB views)
| Table | Key | Columns |
|---|---|---|
| `zone_state` | `zone_id` (33 DGCI&S units incl. `OT`) | name, lgd_state_code, centroid |
| `zone_district` | `lgd_district_code` | state zone, geometry ref, population, employment priors |
| `node` | `node_id` | type (port, ICD, MMLP, plaza, station, siding), lat/lon, zone |
| `obs_road_value_pair` | period, o, d | value_cr, source_release |
| `obs_road_value_chapter` | period, state, chapter, flow (out/in/internal) | value_cr |
| `obs_rail_pair_chapter` | period, o, d, chapter | tonnes |
| `obs_rail_station_chapter` | period, o_station, d_station, chapter | tonnes |
| `obs_gst_monthly` | month, state, flow | bills, value_cr |
| `obs_plaza_month` | month, plaza_id, vehicle_class | transactions, amount |
| `obs_port` | period, port, commodity, direction | tonnes |
| `ledger_cube` | run_id, period, o, d, commodity, mode | p05, p50, p95, point, unit |
| `lens_od` | run_id, period, o_district, d_district, commodity, mode | point, p05, p95, prior_dominated |
| `bench_result` | run_id, test_id | metric, value, target, pass |

Every row carries `source_release` and `parser_version`. Raw files are immutable under `data/raw/<source>/<release>/`.

### 3.2 Pipeline gates (red/amber/green)
1. **Fetch:** file present, checksum new or unchanged.
2. **Parse:** schema matches; totals equal the document's own printed totals (within 0.5%).
3. **Reconcile:** cross-source identities. Examples: road outward = inward = matrix off-diagonal (incl. OT) [V holds exactly for FY23-24]; rail Table V total = Table VII total.
4. **Quarantine:** any failure keeps the release out of fits and flags it in the Run Console.
5. **Publish:** release enters `obs_*` with a new version.

Known quirks to handle [V]: IHMCL Nov-2026 PDF titled "Oct"; the plaza set grows 730 → 1,270; one DGCI&S rail file name breaks `unzip` (use Python `zipfile`); the state alias `CHATTISGARH`.

### 3.3 "Other Territory"
29.5% of FY23-24 inter-state road value has OT as origin or destination [V]. It is modelled as a latent zone. The Ledger allocates OT cells to ports and small UTs in proportion to DGCI&S port-wise EXIM value by chapter [I]. The OT share is reported in every release, and a sensitivity run (allocate by population instead) shows how much the answer depends on it.

---

## 4. Tier 1: Ledger (ADR-0001, ADR-0002)

**Problem.** Find X[o,d,k] ≥ 0 such that Σ_k X = T[o,d] (pair totals), Σ_d X = O[o,k] (outward by commodity), Σ_o X = I[d,k] (inward by commodity), closest in KL divergence to a seed S[o,d,k].

**Algorithm.** 3-D iterative proportional fitting (Furness), in log space, until the max relative margin error is < 1e-7. Margins are first reconciled to a common grand total and commodity totals (`road_cube.reconcile`). Converges in 20–1,000 iterations; 2 s for 33 × 33 × 90 on the M4 Pro [V].

**Seed.** Uniform for the public Ledger (max-entropy, nothing invented). The Lens supplies a learned seed for its own use.

**Uncertainty.** Monte Carlo: log-normal noise on pair totals (σ = 0.20) and chapter margins (σ = 0.10), 30–100 draws, giving p05/p50/p95 per cell. FY23-24 value-weighted band = ±38% of the point estimate [V]. Calibrate σ later from revisions between releases.

**Modes.** Road (value), rail (tonnes), IWT and coastal (tonnes) are separate Ledger cubes. They are joined in the Lens through value density.

**Monthly roll-forward.** Ledger(month) = Ledger(base year) × state outward/inward growth from GST monthly e-way-bill values (2-D IPF on the base cube to the new monthly margins). Rail monthly loading adjusts the rail cube similarly.

**Measured accuracy [V, R10].** On the fully published rail cube (31 states × 44 chapters, 1,050 Mt held out):

| Method | CPC | Misallocated |
|---|---|---|
| Distance gravity on commodity margins (World Bank FDM style) | 0.678 | 32.2% |
| 3-D Furness with pair totals (Ledger, uniform seed) | 0.833 | 16.7% |
| 3-D Furness, commodity-specific gravity seed | 0.847 | 15.3% |
| Ledger with 20% noise on pair totals | 0.816 | — |

---

## 5. Tier 2: Lens

All blocks are JAX arrays (ADR-0014; trained on the DGX B200, run on CPU per ADR-0016); parameters θ are fitted by Adam / L-BFGS through the whole chain.

### 5.1 Zones and skims
LGD districts (~780) + nodes. Generalised cost c[i,j,m] per mode from AequilibraE skims on the national graph (ADR-0008): time × value of time + distance × ₹/tkm (NCAER modal cost priors) + transfer penalties.

### 5.2 Generation (district production/attraction by commodity group)
P[i,g] = state Ledger outward[s(i),g] × share[i,g], share = softmax(w_g · z_i). z_i = district covariates: industry employment (Economic Census / ASI where available), population, crop output (ICRISAT DLD), mineral output (IBM), port/ICD presence, optional AlphaEarth embedding (ADR-0009 ablation). Same for attraction. Cross-check transfer with leave-one-state-out.

### 5.3 Distribution: learned three-way seed + exact Sinkhorn layer
seed[i,j,g] = exp(−β_g(θ) · c[i,j] + Σ_h γ_{h,g} · z_{ijh}), with pair covariates z: same state, shared border, DFC adjacency, rail siding connectivity, port hinterland. X = Sinkhorn(seed; P, A) for K unrolled iterations, followed by an **exact aggregation constraint**: district flows summed to state pairs equal the Ledger cell (a second IPF step at state × state × group level). This keeps the Lens consistent with official statistics by construction.

### 5.4 Mode and chain choice
Multinomial logit over {road, rail, rail+road via terminal, coastal, IWT} on generalised cost, with commodity-specific constants. Calibrated so that state-level rail tonnes match the rail Ledger. Labelled "reduced-form chain choice (ADA-inspired)", not a full logistics-chain model.

### 5.5 Units and vehicles
Tonnes = value / value_density[g] (learned jointly from road value and rail tonnes for commodities moving by both). Truck trips = tonnes × (1 + e) / payload[class]. Only (1 + e)/payload is identified (R9); report it as such.

### 5.6 Assignment and observation model
K = 3–5 diverse paths per OD (path-size logit), fixed per scenario. A sparse incidence matrix maps OD truck flows to plazas. Expected plaza count = Σ paths × observability factor (short trips bypass plazas). Likelihood:
- negative binomial on plaza × class × month counts;
- log-normal on Ledger value cells (weight by band);
- log-normal on rail tonnes and port tonnes;
- trip-length band constraint (e-way-bill distance bands: < 100 km 44%, …, > 2,000 km 4%, FY20-21 [I]).

### 5.7 Fitting and uncertainty (ADR-0006)
MAP fit (Adam → L-BFGS) with priors on all θ; 8–16 ensemble members with perturbed priors and bootstrapped observation sets; Laplace check; state-level NUTS reference model on CUDA. Cells whose posterior band is ≥ 80% of the prior band are tagged `prior_dominated`.

Runtime budget: < 10 min per national fit on the M4 Pro (calibration kernel 58 ms per iteration measured, R4) [I].

---

## 6. Bench (ADR-0013)

| Test | Data | Metric | Target (pre-registered) |
|---|---|---|---|
| B1 Rail cube recovery | DGCI&S rail Table V | CPC, misallocation | CPC ≥ 0.83 [V achieved] |
| B2 River cube recovery | DGCI&S river tables | CPC | report (run 10 Dec: Furness 1.00, gravity 0.65; 48 non-zero cells, so not informative) |
| B3 Station-level recovery | Table VII aggregated to districts | CPC at district level | report; this is the district-resolution evidence |
| B4 Held-out plazas | IHMCL, spatial blocks by corridor | % GEH < 5 (daily-equivalent) | ≥ 60% v1, TAG 85% as stretch |
| B5 Trip-length distribution | e-way-bill bands | mean/SD within 5% | TAG criterion |
| B6 Port tonnes | MoPSW | MAPE by port | report |
| B7 Coal receipts | CEA daily coal | tonnes by plant state | report |
| B8 Transfer | leave-one-state-out | generation error | report |
| B9 Coverage | all held-out | 90% band coverage | 85–95% |

The Bench runs in CI on every merge and with every monthly release; the scorecard is the first screen in the app.

---

## 7. Scenario and optimiser

**Levers:** link cost/time (new corridor, upgrade, closure), terminal opening (MMLP, ICD), tariff (DFC/rail ₹/tkm), mode constants (policy push), demand shocks (SACHET alert region, commodity growth).

**Runner:** a scenario = typed config (Pydantic) → Lens re-run from the fitted θ with levers applied → diff vs reference with ensemble bands. Outputs: tonne-km by mode, ₹ logistics cost, CO₂ (mode emission factors), truck-km by district (road-safety exposure), corridor loads.

**Policy gradients:** ∂(objective)/∂(lever) via autograd on the differentiable Lens, used to rank many candidate interventions cheaply; top candidates are verified by full runs.

**Portfolio MILP (HiGHS):** maximise Σ benefit_i x_i − λ · risk_i x_i subject to Σ cost_i x_i ≤ B, logical constraints (exclusive alternatives, prerequisites), x binary. Benefits are linearised from gradients, then verified. Output: an efficient frontier over B with bands.

**Value-of-data planner:** for candidate observations (directional counts at plaza p, WIM at site s, a port's commodity split), estimate the expected posterior-variance reduction of chosen targets (e.g., empty-running bound on corridor c) with the Laplace approximation; rank per ₹ of collection cost.

**Corridor Imbalance Index:** observed directional ₹ imbalance (T[o,d] − T[d,o]) / (T[o,d] + T[d,o]) per state pair and commodity group, plus rail tonnes imbalance; the empty-running bound is derived from it through value density and payload, with bands.

---

## 8. Agents and API (ADR-0010)

- **REST (FastAPI):** `/runs`, `/runs/{id}/ledger`, `/runs/{id}/od`, `/bench/{id}`, `/scenarios` (POST config, GET result), `/export/omx`.
- **MCP (FastMCP):** tools `run_scenario`, `query_cell`, `compare`, `explain_band`, `export`. Each tool returns values with a receipt `{run_id, param_version, table, key}`.
- **Analyst (PydanticAI):** plain language → typed scenario config → tool calls → memo. A renderer refuses to display any number without a receipt. 50-question frozen eval in CI.
- **Model doctor:** reads Bench residuals; proposes structural changes (e.g., add a hub affinity) as PRs; humans approve.
- **LLM:** local gpt-oss-20b via Ollama by default; hosted API fallback; frozen replays for the demo.

---

## 9. Frontend (summary; full spec in `~/NLSD/ui/UI_CONCEPT.md`)

One app with two modes: the **planner console** (dense 2D: Bench, Ledger, corridor, scenario compare, optimiser, analyst, run console) and the **twin view** (3D MapLibre + deck.gl: arcs, extruded corridors, illustrative particles labelled as such). Maps show only Survey of India boundaries (ADR-0007). Static read-only build hosted on Cloudflare Pages + R2; the local build runs live against the API.

---

## 10. Live layer (ADR-0011)
SACHET CAP alerts → "apply as shock" on links in the alert polygon; CEA daily coal → B7 check; feed-freshness panel; ULIP adapter + schema-identical simulator labelled "test harness". Never "real-time twin".

---

## 11. Engineering

| Concern | Choice |
|---|---|
| Env | uv, Python 3.12, `just` tasks, Docker for AequilibraE (no macOS wheel) |
| Data versioning | DVC (remote: R2 or Google Drive) |
| CI | GitHub Actions: ruff, mypy (core), pytest, Bench smoke on 33-zone data, float64 CPU vs float32 MPS parity check |
| Tests | unit (IPF margins exact, metrics), property (IPF preserves margins under random seeds), golden files (parsers vs printed totals), regression (Bench thresholds) |
| Docs | MkDocs Material; data cards per source; model card |
| Licence | Apache-2.0 (ADR-0012) |
| Cost | ₹0 infra for the demo (Cloudflare free tier); hosted LLM fallback ≲ ₹2,000 total [A] |

---

## 12. Build plan (team of 3–5, part-time, AI-written code)

Stage 2 proposal window: 9–18 Dec (submit by 17 Dec). Stage 3 prototype window: 29 Dec 2026 – 18 Jan 2027 (per the team's Stage 2 research note; confirm on the portal).

| Window | Data/Model (ML + data eng) | App (frontend/GIS) | Exit check |
|---|---|---|---|
| 10–17 Dec | Submit Stage 2. Freeze Ledger v0 (road + rail cubes, OT, MC bands); B1 in CI | Design tokens, app shell | Proposal submitted with real numbers |
| 18–28 Dec (pre-build) | Plaza geocoding: 72% done on 10 Dec (`pravah.data.geocode_plazas`); hand-match the busiest of the rest; station → district crosswalk, district priors, skims in Docker | Bench screen + Ledger view (OT reveal) on real data; SoI boundary layer | ≥ 70% of plaza transactions geocoded; B3 runs |
| 29 Dec – 4 Jan (S3 W1) | Lens v1: generation + learned seed + Sinkhorn + exact state constraint | Corridor view + imbalance index; twin view v1 | Lens reproduces Ledger exactly; first B4 GEH numbers |
| 5–11 Jan (S3 W2) | Mode logit, units/vehicles, assignment, likelihood fit, ensemble; scenario runner | Scenario builder + compare; run console | B1–B9 scorecard filled; 2 scenarios with bands |
| 12–18 Jan (S3 W3) | Optimiser + value-of-data; analyst + eval; freeze on 15 Jan | Optimiser frontier, analyst memo, hosted read-only build | 8-minute demo rehearsed twice |

**Cut-lines (drop in this order):** NUTS reference → value-of-data planner → model doctor → IWT/coastal cubes → policy gradients (keep scenario runs) → twin-view particles. **Never cut:** Bench, Ledger, scenario vs reference, uncertainty bands.

---

## 13. Risks
| Risk | Effect | Mitigation |
|---|---|---|
| Plaza geocoding < 50% | B4 weak | Use corridor-level aggregates; report coverage honestly |
| Rail recovery does not transfer to road | Ledger accuracy unknown for road | B2 river test done but too sparse; synthetic road twin with known truth |
| OT semantics wrong | 30% value misallocated | Sensitivity run; ask NLDSL/GSTN in outreach |
| Year mismatch (road FY23-24, rail FY24-25) | Joint fit bias | Roll road forward with GST monthly growth |
| Jury knows IIT-Freight's FASTag model | "Not new" | Position as complementary commodity OD layer; show the Ledger + Bench |
| AI-written code nobody understands | Q&A failure | Every module owner explains their ADR in a 5-minute dry run |
