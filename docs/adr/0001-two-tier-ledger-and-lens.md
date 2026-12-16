# ADR-0001: Two-tier engine — Ledger (exact reconciliation) + Lens (behavioural model)

Status: Accepted · 10 Dec 2026 · Evidence: R11 §3.2, R10, World Bank WPS8337 (R0 §5)

## Context
India publishes freight as disconnected margins: e-way-bill value (state × state; HS × state), rail tonnes (state-pair × HS; station-pair × HS), port and IWT tonnes, toll counts. A single opaque fit that mixes reconciliation and behavioural assumptions hides what is observed and what is modelled, which IIT/IIM jurors and NLDSL staff will both probe.

## Decision
- **Tier 1, Ledger:** reconcile every official release into one consistent state × state × commodity × mode table per period by IPF to the published margins (max-entropy relative to a seed), with Monte-Carlo bands from margin noise and an explicit latent zone for "Other Territory".
- **Tier 2, Lens:** district downscaling, generalised-cost gravity, mode/chain choice, vehicles and empties, assignment, plaza likelihood, scenarios. It is constrained to reproduce Tier 1 exactly at state level (a final differentiable IPF layer).

## Alternatives rejected
Single differentiable model fitted to everything (hides provenance); pure ODME (fits counts, recovers demand worst, per arXiv 2611.09678); pure World-Bank-style gravity (half the recoverable structure lost, R10).

## Consequences
+ Official statistics stay consistent by construction; every Lens number can be traced to a Ledger cell. + Two speeds: Ledger in seconds, Lens in minutes, matching the WB's "fast policy model + detailed model" advice.
− Two code paths to maintain; Lens must carry the IPF layer in its gradient.
