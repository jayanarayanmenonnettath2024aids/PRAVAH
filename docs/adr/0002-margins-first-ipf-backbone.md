# ADR-0002: Margins-first 3-D Furness/IPF backbone; learn only the three-way seed

Status: Accepted · Evidence: R10 experiment on DGCI&S rail cube FY2024-25 (pravah/outputs/rail_recovery.json)

## Context
On the fully published rail cube (31 states × 44 HS chapters, 1,050 Mt inter-state), a commodity gravity model using commodity margins + trip length recovers CPC 0.68 (32% of tonnes misallocated). 3-D Furness using the state-pair totals too recovers CPC 0.83 (17%). A commodity-specific gravity seed lifts it to 0.85 (15%). A single-β seed adds nothing, because β·d_ij is a two-way term absorbed by the pair margin. Under 20% margin noise CPC stays at 0.816.

## Decision
The distribution core is IPF to published margins. The free parameters θ live only in the seed's three-way terms: commodity-specific deterrence on generalised cost, port/hub/ICD affinities, pair × commodity covariates (DFC adjacency, rail connectivity, port hinterland). θ is fitted by gradient through an unrolled IPF (Sinkhorn) layer against *independent* observations: plaza counts, rail station OD, port tonnes, coal receipts.

## Consequences
+ The calibration claim is precise: "we learn three-way structure the margins do not determine". + Published-cube recovery becomes a standing benchmark (ADR-0013).
− Results on rail may not transfer to road; repeat on river tables and a synthetic road twin.
