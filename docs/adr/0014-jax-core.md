# ADR-0014: JAX + NumPyro core; PyTorch only for pre-trained encoders

Status: Accepted (10 Dec 2026) · Supersedes ADR-0003 · Evidence: R12 §2

## Decision
The Ledger, Lens, synthetic generator, learned-prior estimator (E6) and Bayesian bands are written in JAX (jit, vmap, scan), with Equinox or Flax for networks, Optax for optimisers, NumPyro/BlackJAX for inference and Orbax for checkpoints. PyTorch stays only where pre-trained encoders live (SatCLIP, Clay, Prithvi, TerraMind), run offline to produce district embedding files.

## Why
- Measured on the M4 Pro CPU (780 × 780 × 20 sweep + 4-chain logit): JAX 34.0 ms vs PyTorch 61.8 ms per sweep with gradient; 15.8 vs 19.0 ms forward.
- The B200 now does the heavy work (millions of synthetic worlds, NUTS); vmap over worlds and scenarios is the natural shape of that work.
- ADR-0003's blocker (no JAX GPU on Mac) no longer matters: Macs run JAX on CPU, which is faster than PyTorch there anyway.
- All chosen libraries are Apache-2.0 or MIT (PyPI metadata checked 10 Dec).

## Consequences
- On the DGX use NVIDIA's JAX container (26.02 ships JAX 0.9.0.1 on CUDA 13.1); check `jax.devices()` on day one. `jax[cuda13]` wheel support for sm_100 is not verified.
- float64 is available on CPU/GPU (`jax_enable_x64`): the float32 log-space workaround from ADR-0003 is now optional; CI still checks float32 vs float64.
- Existing PyTorch code (calibration prototype, `rail_recovery.py` is NumPy) is ported; the IPF is NumPy today and ports directly.
- Team members debug functional code; mitigated because agents write it and tests pin behaviour.
