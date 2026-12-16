# ADR-0003: PyTorch for the differentiable core (not JAX, not Julia)

Status: Superseded by ADR-0014 (10 Dec 2026) · Evidence: R3 §7, R4 benchmarks on the team's M4 Pro

## Decision
PyTorch 2.15 with float32 on Apple MPS (development) and CUDA (lab GPU, batch ensembles). NumPyro is used only for the small state-level NUTS reference model, on the CUDA box.

## Why
- The calibration kernel (780 × 780 × 20 logit + sparse incidence) measured 58 ms/iteration on MPS vs 1.26 s on CPU; calibration is the hot spot, not routing.
- jax-metal has had no release since Oct 2024, and JAX removed its Metal docs in Jan 2026, so there is no JAX GPU on the team's Macs. jaxopt is unmaintained.
- The team knows PyTorch; AI-written code still has to be debugged and defended by the team.

## Rejected
JAX + NumPyro core (Mac GPU gap); Julia SciML (ecosystem isolation from DuckDB/GIS); Rust autodiff (immature).

## Consequences
MPS has no float64: keep the IPF in log space, check accuracy against a float64 CPU run in CI.
