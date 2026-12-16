# ADR-0015: Synthetic data trains and tests; only real held-out data proves accuracy

Status: Accepted (10 Dec 2026) · Evidence: R12 §3, §5; challenge FAQ allows simulated/dummy datasets

## Decision
1. A synthetic generator (JAX, B200) draws complete district × district × commodity × chain worlds from real covariates and real network skims, using several deterrence families and payload/empty-running draws, then produces the same published tables we observe, with noise, rounding and suppression.
2. Uses: (a) known-truth recovery tests for every estimator, including road at district level; (b) training data for the learned-prior estimator E6; (c) a labelled simulated ULIP/FASTag feed; (d) labelled shocks for scenario and anomaly tests.
3. Guard against the inverse crime: the generator is richer than any fitted model, and recovery is reported with one generator family held out of training.
4. Every accuracy number shown to the jury comes from real held-out data (Bench B1-B9). Synthetic scores are labelled "synthetic" in reports and in the UI.
5. Encoders are never judged on synthetic targets (circular); only on real ones.

## Consequences
E6 enters the default model only through ADR-0009's gate. If it fails, the negative result is reported and E5 stays.
