# PRAVAH evidence run

2026-12-12T12:51:20 on macOS-27.2.1-arm64-arm-64bit (arm), Python 3.12.13. Total 435 s. Raw input files hashed: 1069. Result: ALL PASS.

| Step | What | Seconds | Headline checks |
|---|---|---|---|
| E2 | Ledger audit: DGCI&S vs GSTN | 0.4 | FY23 clean-state log correlation (outgoing): 0.999635 (pass) |
| E1/E9 | Road back-test FY23 -> FY24 | 1.0 | CPC, last year fixed, published totals: 0.943722 (pass)<br>CPC, gravity, published totals: 0.870335 (pass)<br>CPC, last year fixed, GSTN shares: 0.861882 (pass)<br>flagged interstate cells: 2 (pass)<br>flagged share of matched FY23 interstate value: 0.768766 (pass)<br>flagged share of full FY23 interstate value: 0.570019 (pass)<br>GSTN current-year totals with previous scaling: 0.772993 (pass) |
| E3 | Rail commodity-cube recovery | 2.8 | CPC, target-derived commodity trip length: 0.8468 (pass)<br>CPC, World Bank-style gravity: 0.6783 (pass) |
| E23 | Annual rail reconstruction with prior history | 0.8 | 2022-23 persistence CPC: 0.874816 (pass)<br>2022-23 margins_only CPC: 0.82585 (pass)<br>2022-23 historical_ipf CPC: 0.947225 (pass)<br>2023-24 persistence CPC: 0.888996 (pass)<br>2023-24 margins_only CPC: 0.826093 (pass)<br>2023-24 historical_ipf CPC: 0.955168 (pass)<br>2024-25 persistence CPC: 0.900306 (pass)<br>2024-25 margins_only CPC: 0.832612 (pass)<br>2024-25 historical_ipf CPC: 0.950911 (pass) |
| E4 | River repeat | 2.0 | ran |
| cube | National road commodity cube FY24 | 0.6 | interstate value in Other Territory: 0.295 (pass) |
| ihmcl | Clean FASTag plaza panel | 1.0 | ran |
| E10a | FASTag PDF parse vs IHMCL Excel (Apr-Nov 2026) | 0.8 | matched plaza-months: 8522 (pass)<br>exact plaza-row match, cleaned parse: 0.9998 (pass) |
| E10 | E-way bills vs FASTag heavy trucks | 0.4 | YoY corr heavy trucks vs e-way bill count: 0.534275 (pass) |
| E10b | Plaza cross-check | 1.0 | ran |
| rail | Parse DGCI&S station table (Table VII) | 14.9 | ran |
| geo | Place stations and sidings in districts | 31.0 | endpoint tonne share placed: 0.766 (pass) |
| geochk | Station placement check on known stations | 23.4 | same district, known-location stations: 0.9451 (pass) |
| atlas | Rail atlas with reviewed district matches | 1.1 | tonnes mapped at both ends: 0.5933 (pass)<br>original mapped share: 0.489972 (pass) |
| cov | District covariates (Kontur, OSM, WRI, GeoNames) | 12.0 | ran |
| E17 | REAL district test: rail, held-out states | 5.7 | district OD CPC, mixture of proxies: 0.2078 (pass)<br>district OD CPC, population shares: 0.049 (pass)<br>diagnostic CPC, true district totals: 0.4677 (pass) |
| E19 | Coal: DGCI&S rail vs Ministry of Coal despatch | 1.1 | rail share of inter-state coal despatch: 0.869 (pass)<br>pair-share overlap (CPC): 0.7577 (pass) |
| E11 | Monthly roll-forward of state totals | 0.7 | outgoing h=1 wape: 0.0303 (pass)<br>outgoing h=1 p90_wape: 0.098831 (pass)<br>outgoing h=1 max_wape: 0.125241 (pass)<br>outgoing h=2 wape: 0.0331 (pass)<br>outgoing h=2 p90_wape: 0.069537 (pass)<br>outgoing h=2 max_wape: 0.124304 (pass)<br>outgoing h=3 wape: 0.0348 (pass)<br>outgoing h=3 p90_wape: 0.071281 (pass)<br>outgoing h=3 max_wape: 0.13901 (pass)<br>incoming h=1 wape: 0.0329 (pass)<br>incoming h=1 p90_wape: 0.090473 (pass)<br>incoming h=1 max_wape: 0.174813 (pass)<br>incoming h=2 wape: 0.0403 (pass)<br>incoming h=2 p90_wape: 0.081761 (pass)<br>incoming h=2 max_wape: 0.148739 (pass)<br>incoming h=3 wape: 0.0421 (pass)<br>incoming h=3 p90_wape: 0.100964 (pass)<br>incoming h=3 max_wape: 0.154763 (pass)<br>within h=1 wape: 0.0398 (pass)<br>within h=1 p90_wape: 0.106952 (pass)<br>within h=1 max_wape: 0.145045 (pass)<br>within h=2 wape: 0.044 (pass)<br>within h=2 p90_wape: 0.094782 (pass)<br>within h=2 max_wape: 0.155556 (pass)<br>within h=3 wape: 0.0512 (pass)<br>within h=3 p90_wape: 0.106667 (pass)<br>within h=3 max_wape: 0.176035 (pass) |
| issued | Check local forecast hashes and available actuals | 0.6 | forecast bodies present: 1 (pass)<br>pooled within-state mean WAPE h=1: 0.054327 (pass) |
| planner | Offline corridor planner | 0.4 | embedded model data: 1 (pass) |
| E12 | Western DFC scenario vs reference | 0.8 | base rail Mt in FY2023-24: 69.6656 (pass)<br>median illustrative Mt diverted per year: 6.39406 (pass) |
| road | OSM national road graph, district road km and hours | 87.5 | network km, motorway+trunk+primary: 368800 (pass) |
| E18 | Route assignment vs FASTag heavy trucks | 79.6 | positive-load test sites: 93 (pass)<br>all test sites: 142 (pass)<br>held-out plaza log corr, positive loads only: 0.2924 (pass) |
| E24 | Grouped plaza validation | 1.0 | held-out state median CPC, local peak and class: 0.66567 (pass)<br>state holdout median WAPE: 0.69451 (pass)<br>mean baseline: 0.61911 (pass) |
| E6 | Synthetic district recovery (12 worlds) | 164.4 | ran |
