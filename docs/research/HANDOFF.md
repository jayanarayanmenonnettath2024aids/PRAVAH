# PRAVAH handoff · 12 December 2026

**Start here.** Open the [offline planner](../../outputs/PRAVAH_Planner.html), then read the current Stage 2 evidence draft (kept outside this repository) and the [research decisions](DECISIONS.md). Older reports, presentations and the prior review are historical. No submission, deployment, recurring job or external communications were made.

## What is ready

- **Annual rail** has four years of checked inputs and three historical comparisons. History plus current controls achieves .947–.955 CPC. Keep the word “reconstruction” attached to these numbers.
- **Monthly values** use the corrected seasonal forecast. Use the original and experimental forecast files as saved. Score them against future source releases. The [status file](../../outputs/preregistered/scores.json) records which actuals are present.
- **District experiments** have 16 new source-linked facility assignments, stricter validation and paired tests on both coverage sets. The five-split mixture score of .2065 is too low to treat a single district estimate as an observed movement.
- **Road experiments** include corrected graph costs, a grouped toll-plaza comparison and explicit denominator checks. Keep road values in rupees. The annual road table is older than rail.
- **Offline demo** covers one planning decision. In the all-pairs view, reset to 15% rail cost reduction. Select Gujarat → Haryana and enter 0.25 Mt/year capacity. The diversion median falls from 0.782 to 0.250. Export the CSV and reset. Desktop (kept outside this repository) · Mobile (kept outside this repository) · Export (kept outside this repository). The browser test used a localhost static copy. The model grid is embedded in the HTML.

## Reproduce and recover

Follow the [runbook](../../README.md). The isolated pytest log (kept outside this repository) covers 17 tests. The [full evidence](../../outputs/EVIDENCE_FULL.md) covers 25 steps and 71 numeric checks. Six steps check successful execution only, including the synthetic trial. Do not count these as additional model accuracy validations. Both runs used the existing locked environment, shared raw inputs, six precomputed CSVs and the two forecast files. This verifies a seeded rerun. Rebuilding all seed CSVs from scratch and running optional ML, LLM and OCR benchmarks remain separate work.

The first full run began before a numerical correction to zero cost change. Its original manifest (kept outside this repository) is retained for comparison. The authoritative full manifest is from the separate repeat on frozen source. Run the following from the NLSD root to verify source, data, forecasts, export, word counts and agreement of the numerical checks, then reproduce the two supplemental studies if needed.

```sh
pravah/.venv/bin/python research/upgrade_2026-12-12/verify_release.py
pravah/.venv/bin/python docs/research/rail_memory.py
pravah/.venv/bin/python research/upgrade_2026-12-12/forecast_audit.py
```

Verification log (kept outside this repository) · [Full manifest](../../outputs/evidence_full.json) · Before snapshot (kept outside this repository) · Release archive (kept outside this repository)

The release archive is for local handover. It includes model source, tests, dependency lock, six derived seeds, forecast files, selected outputs and research notes. The 2.7 GB raw tree, Python environment and before snapshot are separate. Extract into a new directory with the same layout. Supply the corresponding data/raw snapshot and install the locked environment before rerunning. Never unpack over ongoing work. The earlier review scripts refer to the original analysis and may replace historical outputs if rerun.

## Next work, in order

| Priority | Work and reason | Proposed decision rule |
|---|---|---|
| 1 · Data | Verify remaining facilities against station codes and district records. Start with Odisha, Chhattisgarh and Jharkhand, with 135.79, 97.65 and 73.88 Mt of originating traffic missing one or both districts. Investigate MTPK and PSRS before assigning either. Serving station and plant may differ. | Require a facility identity and a district source. Review the 16 inferred assignments independently. Aim for 65% paired coverage. Compare the unchanged and expanded sets separately. |
| 2 · Forecast | Ingest the next complete GSTN panel in a copy. Check months, units, codes and national directional discrepancies. Run the score command before retraining. For new monthly releases, save both forecast versions before seeing actuals. | After 12 new one-month targets, consider promotion per series only if mean WAPE falls by ≥5% relative, at least 7 months improve and the worst error does not rise by more than one percentage point. |
| 3 · Rail | On the next compatible year, test the fixed history seed and the [returning-cell variant](rail_memory.py). Record overlap on new flows and tonnes allocated to empty cells. | Keep the established method only if it beats persistence and controls-only CPC. For the variant, require at least 2 percentage points more new-volume recovery without reducing overall CPC or increasing false positives. |
| 4 · District | Test commodity-specific facility throughput from dated public receipts, dispatch or capacity records. Avoid variables derived from the same station target. | Retain the [paired rule](ablation_rule.txt) on unchanged and expanded samples. Reserve a fresh geographic split for confirmation. |
| 5 · Roads | Improve plaza matching by point-to-segment distance and road identifier. Test multiple route choices and vehicle classes separately. Keep every zero-load site and compare the same sites in both models. | Use an untouched fiscal year or corridor. Aim for ≥.02 CPC over class plus local load and lower WAPE on the same sample. Do not infer tonnes without payload data. |
| 6 · Operations | Build explicit seed-generation commands, test a raw-only rebuild, check annual road availability and monitor the monthly railway and coal series. | Verify seed hashes or explain differences. Track [source dates](../../outputs/FRESHNESS.md). The CEA archive contains 865 of 893 days through 10 December. Retrying the 28 gaps recovered none. Treat missing observations as missing. |

**Record every research cycle** in a dated directory. Save the source URL and retrieval date, data fingerprint, question, evaluation split, decision threshold, commands, results by slice, rejected models, limitations and the next unresolved test. Keep forecasts immutable and preserve previous evidence before refreshing a dataset. Numeric regression checks protect this release. On new data, inspect any changed value before setting a new reference.
