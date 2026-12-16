# ADR-0016: Train on the DGX B200, run on standard hardware

Status: Accepted (10 Dec 2026) · Evidence: FTM rubric "run time on standard hardware"; R12

## Decision
- B200: synthetic world generation, E6 training, NUTS reference runs, encoder embedding extraction, time-series foundation-model challengers, larger local LLMs for analyst development.
- Standard hardware (a laptop or a single CPU server): the monthly Ledger run, E6 inference (forward pass + IPF), scenarios, the optimiser, the UI and the analyst (gpt-oss-20b or hosted fallback). The live demo runs here.
- Every B200 product is a versioned file (weights, posterior samples, embeddings) under DVC, so NLDSL can rerun the model without the B200.
- Report run times on both, and state in the handover which steps need a GPU (training only).

## Consequences
CI runs the full monthly pipeline on CPU against saved weights. Retraining E6 is a documented, occasional job, not part of the monthly run.
