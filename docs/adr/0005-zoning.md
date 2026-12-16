# ADR-0005: Zoning — LGD districts for outputs, 33 DGCI&S zones for calibration

Status: Accepted · Evidence: R2

## Decision
Output zones: current LGD districts (790 listed by LGD in Dec 2026) plus nodes for major ports, ICDs, MMLPs and border crossings. Calibration zones: the 33 DGCI&S state units (incl. "Other Territory"). A versioned crosswalk maps district polygons (geoBoundaries ADM2, 735 units, 2021 vintage, ODbL; replace with official LGD/SoI geometry when obtained) to LGD codes and to calibration zones. New districts inherit parent shares until data exist.

## Consequences
District outputs are labelled "downscaled" with bands; MAUP sensitivity (state vs district fit) is reported, as Pani's zoning work would expect.
