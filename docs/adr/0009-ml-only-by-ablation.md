# ADR-0009: ML components only through pre-registered ablations

Status: Accepted · Evidence: R3

## Decision
No ML component enters the default model unless it beats a named simple baseline on a pre-registered held-out test (leave-one-state-out, leave-plaza-out, rolling-origin), and also beats a random-vector negative control where relevant. Candidates: AlphaEarth district embeddings (Earth Engine reduceRegions, CC-BY 4.0) for district priors; LightGBM / hierarchical Bayes / TabPFN-v2 for prior imputation; Chronos-2 for nowcast vs seasonal-naive/ETS. Rejected outright: GeoCLIP, TorchSpatial, OlmoEarth (licence), ST-GNNs and graph transformers (data rhythm), OD diffusion generators, and LLM-estimated numbers.

Amended 10 Dec 2026 (R12, ADR-0015/0016): with a DGX B200 and synthetic training worlds, the learned-prior estimator E6 (Deep-Gravity-style deterrence trained on synthetic worlds, then exact IPF reconciliation) joins the candidates, and Clay/Prithvi/TerraMind/SatCLIP move from rejected to low-priority ablation candidates behind AlphaEarth. Chronos-3 and TimesFM 2.5 run on the B200 as nowcast challengers. The gate itself is unchanged: real held-out data only.

## Consequences
A short, defensible ML story ("we tried X; it helped/didn't by Y on held-out data").
