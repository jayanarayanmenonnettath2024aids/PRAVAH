# ADR-0011: Live layer scope — "living model", not "real-time twin"

Status: Accepted · Evidence: R0 (FTM rubric has no real-time criterion), R6

## Decision
Build only: (1) monthly refresh from official releases (GST monthly e-way bills, IHMCL monthly, rail monthly); (2) NDMA SACHET CAP alerts → "apply as scenario shock" on affected links; (3) CEA daily coal receipts → held-out tonne check on coal-by-rail; (4) feed-freshness panel; (5) ULIP adapter with the observed envelope (`{code,message,error,response:[{response,responseStatus}]}`) and a schema-identical simulator, labelled as a test harness. Budget: 3–5 person-days. Never claim "real-time sync".
