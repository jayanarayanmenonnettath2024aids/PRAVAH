# ADR-0006: Uncertainty — margin Monte Carlo + ensemble + Laplace; NUTS as a reference; report coverage

Status: Accepted · Evidence: R1 §6, R10

## Decision
1. Tier 1: Monte Carlo on published margins (log-normal noise, default 20% pair totals, 10% commodity margins; tune against revisions between releases).
2. Tier 2: an ensemble of 8–16 fits with perturbed priors and bootstrapped observation sets; Laplace on the ~10² behavioural parameters as a cross-check.
3. Reference: a small state-level hierarchical model with NUTS (NumPyro, CUDA) to check ensemble calibration.
4. Every release reports **empirical coverage** of its bands on held-out observations, not only band widths.
District-pair cells whose band is dominated by the prior are tagged "prior-dominated" in data and UI.
