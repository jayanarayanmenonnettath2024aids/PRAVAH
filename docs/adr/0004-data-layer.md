# ADR-0004: Data layer — official releases only, DuckDB + Parquet, versioned; "Other Territory" as a latent zone

Status: Accepted · Evidence: R2, R10 §7

## Decision
- Sources: only official/public releases (DGCI&S road e-way-bill and rail/river workbooks, GST monthly e-way-bill statistics, IHMCL monthly plaza × class, MoPSW/IPA ports, IWAI, CEA coal, LGD, PMGSY, GatiShakti public layers where permitted) plus simulated ULIP-schema feeds. No ToS-violating scraping.
- Storage: raw files immutable under data/raw/<source>/<release>; tidy Parquet in data/derived; DuckDB (+spatial) for joins; DVC tracks releases; every derived table carries source, release and parser version.
- Pipeline stages: fetch → parse → reconcile → quarantine (failed checks never reach a fit) → publish. LLM assistance only for PDF-table drift, always followed by deterministic reconciliation checks.
- "Other Territory" (29.5% of FY23-24 inter-state road value) is kept as an explicit latent zone and allocated to ports/UTs in Tier 1 using port-wise EXIM trade. It is never dropped: dropping it breaks margin consistency (₹73.0 vs 86.7 vs 89.9 lakh cr).

## Consequences
+ Reproducible monthly runs; auditable provenance. − PDF parsers need maintenance (IHMCL layout changes; mislabelled months seen in Nov-2026).
