# ADR-0010: Agents — a verified analyst with receipts and a narrow model doctor; LLMs never produce numbers

Status: Accepted · Evidence: R7

## Decision
- **Verified analyst:** plain language → typed scenario config → tool run (MCP server exposing run_scenario, query_cell, compare, export) → memo. Every number renders with a receipt (run id, parameter version, cell); numbers without a receipt are withheld. 50-question frozen eval (tool selection, argument match, numeric grounding, abstention, replay determinism).
- **Model doctor (narrow):** triages persistent residuals on seeded faults and proposes structural fixes; human approval required; versioned.
- **Value-of-data planner:** Bayesian optimal design (expected posterior variance reduction per candidate observation); the LLM only explains the ranking.
- Not built as agents: event intelligence (becomes an analyst tool), red-team LLM (deterministic sensitivity checks instead), data steward (pipeline with reconciliation; LLM assist for parsing only).
- LLM: pluggable. Default local gpt-oss-20b via Ollama (Apache-2.0); hosted fallback for demos. Frozen responses for replay.
