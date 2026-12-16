# ADR-0013: Validation — TAG-style report + "PRAVAH Bench" rerun every release

Status: Accepted · Evidence: R1 §2 (TAG M3.1 thresholds), R10, R11 §3.3

## Decision
Every release publishes a validation report that separates calibration from validation data and includes:
- published-cube recovery (rail, river): CPC, misallocation, SRMSE;
- held-out plazas (spatial blocks by corridor): GEH on daily-equivalent flows, % GEH < 5 (TAG guideline 85%), slope/R²;
- trip-length distribution mean/SD within 5% of the e-way-bill bands;
- port tonnes and CEA coal receipts vs model;
- leave-one-state-out transfer (generation priors);
- matrix change vs prior (TAG Table 5 style);
- band coverage on held-out data.
Targets are stated before runs and failures are reported, not hidden.

## Amendment (11 Dec 2026, R12 §8)
Held-out plaza error is reported as a road-volume check only. On synthetic worlds, fitting plaza counts lowered held-out plaza error in every variant while district-pair accuracy fell in most, so a held-out plaza score is never presented as evidence of district accuracy. District claims rest on the known-truth test (ADR-0015) and on real held-out state cells (B1, B2).
