# Model card: PRAVAH freight flow model

## What it estimates

Annual and monthly freight flows between Indian states, split by commodity and mode, with district ranges and toll-plaza loads derived from them.

| Output | Unit | Basis |
|---|---|---|
| Road state×state×commodity cube | ₹ crore (e-way bill value) | DGCI&S e-way bill tables, GSTN monthly state totals |
| Rail and river state×state×commodity cubes | tonnes | DGCI&S rail, river and air tables |
| Monthly state totals, rolled forward | ₹ crore | GSTN monthly e-way bill releases |
| District OD (rail) | tonnes, as a range | station and siding tables, district covariates |
| Plaza loads | heavy-truck transactions | road cube assigned on the OSM network, checked against IHMCL/NETC counts |
| Western DFC scenario | Mt/yr, truck trips, CO₂ % | road and rail cubes plus assumed cost and mode-response parameters |

## Method

1. **Audit before modelling.** Compare DGCI&S and GSTN totals state by state; flag cells where the ratio is above 2 or below 0.5 (`pravah.experiments.ledger_audit`).
2. **Margins first.** Fix the published origin, destination and commodity totals, then fill the interior with 3-D Furness / IPF balancing (`pravah.models.distribution.furness_3d`), seeded by last year's structure or by a gravity model with commodity trip-length distributions.
3. **Roll forward** state totals month by month with seasonal × recent-growth and pooled methods (`pravah.models.seasonal`).
4. **Downscale** to districts from a mixture of proxies (population, industry, mines, rail sidings, power plants), reported as ranges.
5. **Assign** district road flows to shortest paths on the OSM motorway, trunk and primary network and compare with FASTag plaza counts.
6. **Route spread (E18b).** Edge times perturbed with lognormal noise (σ = 0.3, 4 draws) and loads averaged, so flow spreads over near-equal routes.
7. **Scenario vs reference.** 4,000 Monte Carlo draws over cost reduction (10–25%), mode response and value density for the Western DFC corridor.

## Evaluation

REAL results are scored on data not used to fit: reconstruction tests receive the target year's published totals and are scored on the detail they rebuild; monthly forecasts are rolling backtests; cross-publication checks compare related releases. Metrics are CPC (Common Part of Commuters; 1 = identical flow pattern), WAPE and log correlation. The headline numbers and their files are in the README results table and [CLAIMS_AUDIT.md](CLAIMS_AUDIT.md). The evidence run passes 71 gated checks across 25 steps in `outputs/evidence_full.json`.

Forecasts in `outputs/preregistered/` were issued before their actuals were published and are scored with `python -m pravah.experiments.preregistered score` (pooled within-state mean WAPE, 1 month ahead: 0.054327, `evidence_full.json` step "issued").

## Intended use

Planning questions where a national picture of who ships what to whom matters more than precision on any single flow: corridor screening, rail-shift potential, checking data releases against each other, and spotting gaps in e-way bill coverage.

## Not intended for

- Enforcement or tax decisions about any firm or state. The audit flags data inconsistencies, not wrongdoing.
- Single district pairs or single plazas. District CPC is 0.21 and plaza log correlation 0.29.
- Treating the Western DFC scenario as a forecast. It assumes full eligibility and no capacity constraint.

## Known weaknesses

- 29.5% of FY2023-24 inter-state road value is booked to "Other Territory" at origin or destination.
- 35% of plazas (by count) are not yet geocoded.
- Plaza fit is modest: held-out log correlation 0.34 with route spread (E18b), 0.27 with all-or-nothing assignment (E18).
- Uncertainty ranges have not been checked for empirical coverage.
- Rail reconstruction for a target year uses that year's published totals. Only the past-only trials (E23 in the evidence run) test true prediction.
