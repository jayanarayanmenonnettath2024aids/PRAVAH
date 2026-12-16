# ADR-0008: Network and assignment — AequilibraE skims, fixed multipath assignment, no equilibrium loop in v1

Status: Accepted · Evidence: R4 benchmarks, R1 §9

## Decision
Simplified national multimodal graph: NH + major SH from OSM (Geofabrik India extract, osmium filter), rail + DFC, national waterways, transfer links at ports/ICDs/MMLPs/goods sheds. Skims with AequilibraE (780-origin skim on a 1M-link proxy: 1.9 s on the M4 Pro). Assignment = K diverse paths per OD, path-size logit, fixed per scenario; sparse OD→link incidence in PyTorch. Plaza flows include an observability factor for short-trip bypass. Congestion effects only in corridor scenarios, by an outer fixed point.

## Notes
AequilibraE has no macOS wheel; the reproducible run is Docker (Linux). Licence traps avoided: python-igraph (GPL-2.0), pandana (AGPL-3.0).
