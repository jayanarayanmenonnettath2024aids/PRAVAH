# Claims audit: Stage 2 form vs repository outputs

Checked on 16 Dec 2026 against `outputs/` produced by the gated evidence run of 12 Dec 2026 (`outputs/evidence_full.json`, `meta.all_pass = true`). Every value below is read from a file; nothing is rounded beyond the precision shown in the form.

Labels: **REAL** = public data, held out · **SYNTHETIC** = known-truth test · **SCENARIO** = assumed parameters.


**Update, 17 Dec 2026.** Headline wording revised after an external review: the rail headline is now E3 (3-D Furness, uniform seed) CPC 0.8326 vs 0.6977 proportional split and 0.6783 gravity, because E5 (0.8468) uses trip lengths derived from the target table. The road result (0.9437) is described as a reconstruction from FY23 structure and FY24 published totals, not a year-ahead forecast. 29.5% "Other Territory" refers to flows with that category at origin or destination. Rows 1-2 below are kept as the original audit record.

| # | Claim in the form | Value in outputs | Source (file → key) | Label | Status |
|---|---|---|---|---|---|
| 1 | Rail cube held-out CPC: PRAVAH 0.847 vs World Bank-style gravity 0.678 | 0.8468 vs 0.6783 | `outputs/rail_recovery.json` → `results["E5 3-D Furness, gravity seed (commodity TLD)"].CPC`, `results["E1 gravity (O_k,I_k) + aggregate TLD"].CPC`; gated in `evidence_full.json` step E3 | REAL | MATCH |
| 1b | Rail cube size 1,049.5 Mt, FY2024-25 | 1049.5 Mt; data = DGCI&S Table V, 2024-25 | `outputs/rail_recovery.json` → `meta.interstate_tonnes_Mt`, `meta.data` | REAL | MATCH |
| 2 | Road back-test FY23→FY24: CPC 0.944 vs gravity 0.870 | 0.94372 vs 0.87033 | `evidence_full.json` step E1/E9 (`CPC, last year fixed, published totals`; `CPC, gravity, published totals`) | REAL | MATCH |
| 3 | FY2023-24 "Other Territory" = 29.5% of inter-state value | 0.295 | `outputs/road_cube_summary.json` → `other_territory_share_of_interstate` | REAL | MATCH |
| 3b | State-pair matrix ₹103.53 lakh crore vs outward/inward totals ₹104.29 lakh crore | 103.527 / 104.293 / 104.293 | `outputs/road_cube_summary.json` → `raw_margin_totals` | REAL | MATCH |
| 4 | "Totals disagree by up to ₹16.8 lakh crore" (earlier drafts) | not computed anywhere in `outputs/` | — | — | NOT FOUND. Removed from the form; do not use |
| 5 | FY2022-23: two flagged state-pair cells hold 77% of matched inter-state value | 2 cells; 0.76877 of matched, 0.57002 of full FY23 inter-state value | `outputs/road_backtest.json` → `flagged_inter_count`, `flagged_share_matched_fy23_inter_value`, `flagged_share_full_fy23_inter_value` | REAL | MATCH. Note: 7 cells are flagged in total, of which 2 are inter-state; "seven" in older drafts counted intra-state cells too |
| 5b | Clean-state log correlation with GSTN 0.9996 | 0.99963 (outgoing, FY23) | `outputs/ledger_audit.json` → `["2022-23"].corr_log_unflagged.out`; gated step E2 | REAL | MATCH |
| 6 | Monthly roll-forward WAPE 3.0% vs same-month-last-year 9.0% | outgoing h=1: 0.0303 (seasonal × recent growth) vs 0.0898 (same month last year); incoming 0.0329 vs 0.0903 | `outputs/monthly_rollforward.json` → `summary[]` (series, h, method, wape) | REAL | MATCH |
| 7 | Western DFC scenario: 6.4 Mt/yr diverted, range 2.6–14.7 | P5/P50/P95 = 2.645 / 6.394 / 14.748 Mt/yr; corridor CO₂ −8.36% / −3.87% / −1.59%; 4,000 draws | `outputs/scenario_wdfc.json` → `diverted_Mt_per_yr`, `corridor_co2_change_pct` | SCENARIO | MATCH. Scope note in file: "Illustrative potential. Eligibility 100%, no capacity constraint." Present as a scenario, not a forecast |
| 8 | About 1,360 toll plazas; 882 located | 1,360 plazas in panel; 855 + 27 = 882 geocoded (64.9%), carrying 71.6% of truck transactions | `outputs/plaza_geocoding_summary.json` | REAL | MATCH |
| 8b | Held-out plaza log correlation 0.29 | 0.2924 (positive-load sites, 93 of 142) | `evidence_full.json` step E18 | REAL | MATCH |
| 9 | District rail test: CPC ~0.18 vs ceiling 0.47 | latest gated run: 0.2078 (mixture of proxies) vs 0.4677 (true district totals); population-share baseline 0.049 | `evidence_full.json` step E17 | REAL | MISMATCH WITH OLD DRAFTS. Use **0.21 vs ceiling 0.47** (0.183 was an earlier run). The form does not quote this number |
| 10 | Full evidence run time and hardware | 434.9 s, Apple M-series (arm64) laptop CPU, Python 3.12.13, 1,069 raw files hashed, all checks pass | `evidence_full.json` → `meta` | REAL | MATCH |

## Not yet supported (do not claim)

- **80% coverage of uncertainty bands.** No output reports empirical coverage. The form now says "uncertainty ranges", not "80% ranges".
- **Real-time sync.** Shown only on labelled synthetic ULIP-style feeds (`../data/synthetic/ulip/`, every row `synthetic=True`). Live feeds need ULIP/NTDR access.

## Plaza fit improvement attempt (E18b, 16 Dec 2026)

New experiment `python -m pravah.experiments.plaza_improvement`, output `outputs/plaza_improvement.json`. E18, its gate and its frozen output are unchanged. Label: **REAL** (held-out FASTag plazas, FY2023-24). Baseline reproduced exactly: seed-0 log correlation 0.2924 on 93 of 142 test plazas.

Rule fixed before running: adopt a variant only if mean held-out log correlation over five random 70/30 splits (seeds 0-4) rises by at least 0.03 and mean CPC does not fall. A leave-one-region-out check was added after the first results, because random splits let regional coefficients learn from neighbours of the test plazas.

| Variant (target: heavy trucks) | Random splits: log corr | CPC | Leave-one-region-out: log corr | CPC | Decision |
|---|---|---|---|---|---|
| V0 baseline (E18 method) | 0.2674 | 0.6330 | 0.2725 | 0.6272 | reference |
| V1 route spread, lognormal edge-time noise σ = 0.3, 4 draws | **0.3366** | 0.6428 | **0.3118** | 0.6338 | **adopted as E18b result**: gains hold out of region and add no fitted parameters |
| V2 regional value density (6 NNLS coefficients) | 0.4132 | 0.6503 | 0.3047 | 0.6337 | not adopted: most of the gain vanishes out of region; North, Northeast and Central coefficients fit to zero, which is not physical |
| V3 = V1 + V2 | 0.4287 | 0.6630 | 0.3027 | 0.6448 | not adopted, same reason as V2 |
| Target heavy + 2-axle trucks (V0 routing) | 0.2932 | 0.6562 | — | — | not adopted: +0.026, below the rule |

What to say: *held-out plaza log correlation improves from 0.27 to 0.34 (mean of five splits) and from 0.27 to 0.31 when whole regions are held out, by spreading flow over near-equal routes.* Do not quote the regional-calibration numbers as an improvement.
