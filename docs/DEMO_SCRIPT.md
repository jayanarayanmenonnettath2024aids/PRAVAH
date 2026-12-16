# Demo script (about 5 minutes)

Every number on screen comes from a file; say which one if asked.

**1. The problem (40 s).** Open `outputs/road_cube_summary.json`. "Two official sources of the same e-way bills disagree: the state-pair matrix sums to ₹103.53 lakh crore, the state totals to ₹104.29. And 29.5% of inter-state value has no destination state. Planners are working from data that does not add up."

**2. The audit (40 s).** Open `outputs/EVIDENCE_FULL.md`, row E2. "Where the sources are clean they agree almost perfectly: log correlation 0.9996. PRAVAH flags the rest. In FY2022-23 just two inter-state cells held 77% of the matched value in dispute."

**3. The ledger works on held-out data (60 s).** Show `docs/figures/rail_cpc_by_method.png`. "Rail, FY2024-25, 1,049.5 million tonnes. We hide the interior of the table and rebuild it from published totals. PRAVAH gets CPC 0.847; a World Bank-style gravity model gets 0.678." Then E1/E9: "Road, FY23 to FY24: 0.944 vs 0.870."

**4. It keeps up month to month (40 s).** Show `docs/figures/monthly_wape_by_method.png`. "One month ahead, state e-way bill value is off by 3.0%, against 9.0% for same-month-last-year. Forecasts in `outputs/preregistered/` were issued before the actuals came out."

**5. Scenario vs reference (60 s).** Open `outputs/PRAVAH_Planner.html` and move the cost-reduction slider. Show `docs/figures/wdfc_scenario_range.png`. "Median 6.4 million tonnes a year shift to the Western DFC, range 2.6 to 14.7. This assumes every eligible shipment can move and no capacity limit, so it is a potential, not a forecast."

**6. What is real-time and what is not (30 s).** "Our accuracy numbers come from public monthly and annual releases. GSTN, NETC, FOIS and the NTDR hold the same streams in real time; PRAVAH's inputs take them once connected. Today we show that path only on synthetic feeds, labelled as such."

**7. Reproduce it (30 s).** Run `uv run --locked python -m pytest -q tests/test_smoke.py`, then show the top of `outputs/EVIDENCE_FULL.md`: "435 seconds on a laptop, 1,069 raw files hashed, every check passes."

**If asked about weaknesses:** district OD CPC is 0.21 (ceiling 0.47 with perfect district totals) and plaza log correlation is 0.29. Both are early, and both are reported in the README.
