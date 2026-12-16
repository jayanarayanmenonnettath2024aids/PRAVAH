# PRAVAH research decisions · 12 December 2026

**Use annual rail reconstruction as the lead result.** It answers how to allocate known totals between commodities and state pairs. Use the monthly test to discuss prediction. Report the measured coverage wherever a district result appears. The earlier review (kept outside this repository) preserves the starting point. [Handoff](HANDOFF.md) covers operations and the next experiments.

CPC is twice the sum of cellwise minima divided by the combined predicted and observed totals. It ranges from zero to one. Only with equal totals does one minus CPC equal the fraction of observed volume that needs reallocating. Monthly WAPE is total absolute state error divided by total observed value for that month. Monthly summaries weight each month equally.

## 1. Use compatible rail history when current totals exist

I checked four annual releases from the [DGCI&S inland trade catalogue](https://old.dgciskol.gov.in/pub_inland.aspx). For each state pair, including internal movements, the sum of Table V chapter weights matches Table I within 0.000002 tonnes. The loader detects header shifts, excludes totals and rejects invalid weights. Earlier files have a different layout. FY2020–21 remains outside this series pending a chapter crosswalk. Annual provenance files record the source archives and workbook hashes.

We hid the interstate state-pair-by-chapter cells and calculated three controls from the reference table. These are each state-pair total, each sending state's chapter totals and each receiving state's chapter totals. Iterative proportional fitting (IPF) starts with a flat table for the controls-only case. The history version starts from 95% rescaled previous flows and 5% of that controls-only estimate, then fits to the same three controls. Missing chapters stay in the scoring universe. Maximum relative aggregate discrepancy must be below 1e-7 for each control family.

| Target FY | Observed Mt | Past table unchanged | Controls only | History + controls | New cell share | New volume recovered |
|---|---:|---:|---:|---:|---:|---:|
| 2022–23 | 1,009.03 | .87482 | .82585 | .94722 | 0.542% | 42.69% |
| 2023–24 | 1,037.73 | .88900 | .82609 | .95517 | 0.320% | 38.92% |
| 2024–25 | 1,049.53 | .90031 | .83261 | .95091 | 0.351% | 49.22% |

Only unchanged history uses no target totals here. The 5% choice came from exploration on the latest transition and stayed fixed for the two earlier checks. Positive cells absent in the prior table make up very little tonnage. Recovery is overlapping tonnes divided by observed tonnes in those cells. A high aggregate score hides weakness in this slice. [Run](../../outputs/rail_history.json) · [Chapters](../../outputs/rail_history_chapters.csv) · [Implementation](../../src/pravah/experiments/rail_history.py)

**New trial with two past years.** [Code](rail_memory.py) and [results](rail_memory.csv) separate prediction using historical tables alone from conditional reconstruction. A 95/5 mixture of last year and the rescaled older year raised past-only CPC by just .00024 and .00037 and increased predicted tonnes in empty cells. Extrapolating half the latest growth improved CPC twice but increased FY2024–25 absolute error. Keep the unchanged table as the forecasting benchmark.

Under identical controls, giving the older table 2.5% weight raised CPC to .95639 and .95148 but reduced new-cell recovery in both comparisons. Adding prior activity only where last year was zero improved recovery from 38.92% to 40.66% and from 49.22% to 50.71%. Overall CPC moved less than .0001. Test the latter idea on the next compatible year before considering adoption.

**Other diagnostics.** The older .847 rail result derives commodity trip lengths from the target. Our .678 gravity implementation has fewer inputs. Neither score describes an external team's measured performance. The perturbation experiment now checks consistent totals and excludes unconverged draws. Only 14/20 rail and 0/20 river trials converged. Avoid quoting river robustness or claiming calibrated uncertainty. [Rail](../../outputs/rail_recovery.json) · [River](../../outputs/river_recovery.json)

## 2. Stabilise the monthly model and retain the challenger separately

The seasonal forecast multiplies the same month a year earlier by the recent three-month year-on-year growth ratio. A zero denominator had been replaced with an arbitrarily small number, producing extreme errors in small territories. Below ₹0.0001 crore of denominator history the [shared implementation](../../src/pravah/models/seasonal.py) now returns the seasonal value. It records fallback states, rejects invalid windows and preserves missing data. The largest within-state one-month WAPE fell from 5,165.17% to 14.50% on the same 43 months. Median performance changed little. This fixes a failure in the tail of the distribution.

| One month ahead, Apr 2023–Oct 2026 | Median WAPE | Mean | Worst | Months ≤5% | Recent 12 mean | Recent 12 pooled mean |
|---|---:|---:|---:|---:|---:|---:|
| Outgoing | 3.03% | 4.22% | 12.52% | 33/43 | 4.63% | 4.58% |
| Incoming | 3.29% | 4.90% | 17.48% | 30/43 | 6.64% | 6.35% |
| Within state | 3.98% | 5.58% | 14.50% | 25/43 | 8.17% | 7.48% |

The challenger blends 75% state growth with 25% national growth. Lower recent mean error in all nine direction-horizon combinations is encouraging. At one month, wins were 5, 6 and 10 of 12 respectively. Earlier within-state mean error increased from 4.57% to 4.64%. The original November/December file is preserved alongside a separate challenger. Local hashes provide reproducibility, with no independent time attestation. Neither target is in the local panel. Do not label those months verified forward predictions. Before (kept outside this repository) · [After](../../outputs/monthly_rollforward.json) · [Periods](../../outputs/forecast_periods.csv) · [Scoring](../../outputs/preregistered/scores.json)

**New uncertainty check.** Following [rolling-origin evaluation](https://otexts.com/fpp3/toolbox.html) and [forecast combination methods](https://otexts.com/fpp3/practical.html), we also tested a warning threshold using the 23rd smallest of the last 24 observed WAPEs for each series and horizon. Only outcomes available through each origin month enter the threshold. In the most recent 12 months the nominal 90% rule covered one-month outgoing, incoming and within-state errors in 11, 9 and 9 months. At three months, within-state coverage fell to 6/12. Keep this as a diagnostic. A calibrated confidence claim would be premature. [Code](forecast_audit.py) · [Thresholds](forecast_threshold_summary.csv)

Across 43 months [national outgoing divided by incoming value](gst_balance.csv) ranges from 0.859 to 0.976 with median 0.948. Check geographic and reporting definitions before imposing a common national total. Preserve the discrepancy as a separate field whenever normalising flows.

## 3. Expand the station atlas and prevent leakage

[Sixteen evidence-linked assignments](../../../data/raw/stations/siding_districts_2026-12.csv) connect facilities to districts using rail, operator and regulator records, including this [East Coast Railway circular](https://eastcoastrail.indianrailways.gov.in/ecor-view/HQ/Head%20Quarter/1763982581269-CC%20No-345G%20-%202025.pdf). The review rejects duplicate codes, inconsistent names or states, and replacement of existing assignments. Inferences give a district only. Facility locations may span administrative boundaries. The 94.51% agreement check on matched known stations cannot validate all inferred sidings.

Of 1,574.99 Mt, 59.33% now have both districts assigned, up from 49.00%. That adds 162.73 Mt and takes the number of district pairs from 18,210 to 18,556. The endpoint statistic of 76.6% answers a different question. [Atlas](../../outputs/rail_district_atlas.json) · [Gaps by origin state](../../outputs/rail_coverage_by_state.csv)

Following the rationale for [structured cross-validation](https://florianhartig.github.io/publications/roberts2017cross/), fit features, weights and distance effects only on flows with both endpoints in training states. Evaluate held-out origins against mapped-subset state-pair and commodity-group controls. For the original footprint the stricter mixture mean is .1790. The expanded footprint scores .2065 across five state splits (.2005–.2107), against population .0490. Different coverage changes the test population. The .4677 diagnostic uses true district totals for one split and is unavailable operationally.

| Five-split mean CPC | Original footprint | Expanded footprint |
|---|---:|---:|
| Existing mixture | .17901 | .20648 |
| Extra powers of proxies | .18128 | .20870 |
| Restrict to rail access | .17953 | .20772 |
| Rail intensity weighting | .17984 | .20457 |

None meets the [advance rule](ablation_rule.txt) of at least .005 mean gain on both footprints with wins on all five splits each. Keep the mixture for research. [40 paired results](../../outputs/district_ablation.csv) · [Split scores](../../outputs/rail_district_seeds.json)

## 4. Keep road validation separate from rail and toll parsing

**Source checks.** The [FY2022–23 workbook](https://old.dgciskol.gov.in/writereaddata/Downloads/20241029163201Road_EwayBill_2022_23.xlsx) matched the local SHA-256. The [FY2023–24 workbook](https://old.dgciskol.gov.in/writereaddata/Downloads/Road_EwayBill_2023_24.xlsx) had a different binary hash but all 10,974 populated cached-value cells matched by address across all five sheets. Keep the local version. Some www-host links returned HTML with HTTP 200, so validate file content on download.

The seven flagged FY2022–23 entries comprise five diagonal cells plus Delhi → Maharashtra and Maharashtra → Gujarat. The latter two represent 76.88% of matched interstate value or 57.00% nationally. Flags require investigation. Keep FY2023–24 Other Territory visible at 29.5% of interstate road value. In the [32-area road exercise](../../outputs/road_backtest.json) the historical adjustment scores .944 with observed new totals, .862 with GSTN shares and known overall value, and .773 with contemporaneous GSTN and previous scaling. All require current information.

**Assignment.** Sparse graph construction had summed parallel links. Choosing minimum impedance for routing avoids inflating costs while retaining physical edges. In a single random split, log correlation .2924 concerns just 93 positive-load test sites. All 142 contribute to CPC .6142 against mean .6018. The updated equal-weight fit changes the comparison with earlier reports.

[Grouped trials](../../outputs/plaza_validation.json) cover 541 plazas, 23 states and 20 overlapping random state splits. Median CPC is .6191 for the training mean, .6369 for road class, .6348 for nearest routed value and .6657 for class plus square root of peak routed value within approximately 2 km of edge midpoints. The latter beat the mean in all splits. Median WAPE remains 69.45%. These results test a same-year proxy against heavy-vehicle transactions. They cannot validate truck tonnage, empty trips or individual district routes. Use [IHMCL reports](https://ihmcl.co.in/etc-transaction-reports) and the [FHWA freight modelling guide](https://ops.fhwa.dot.gov/publications/fhwahop19057/fhwahop19057.pdf#page=198) for the next count checks. [PDF parsing](../../outputs/ihmcl_parse_check.json) matched 8,522 of 9,839 spreadsheet rows by name with 99.98% exact agreement among matches and a maximum total discrepancy of 2.65%.

## 5. Show a transparent scenario

Use FY2023–24 for both modes. Across 20 directions observed rail totals 69.666 Mt and road value totals ₹8.012 lakh crore. At a fixed 15% cut, full eligibility and no cap the [offline planner](../../outputs/PRAVAH_Planner.html) gives 5.589 Mt/year median potential diversion. The [batch case](../../outputs/scenario_wdfc.json) samples 10–25% reductions and gives 6.394 Mt/year (5th–95th percentiles 2.645–14.748). Both use 4,000 draws. The spread reflects assumed parameters. Actual corridor use, spare capacity, value density and response remain unverified. Stable log and exponential functions now give exactly zero shift at zero cost change.
