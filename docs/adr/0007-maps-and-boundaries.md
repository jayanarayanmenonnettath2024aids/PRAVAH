# ADR-0007: Maps — MapLibre + deck.gl, self-hosted PMTiles, Survey of India boundary only

Status: Accepted · Evidence: R4 §6, R8

## Decision
MapLibre GL JS + deck.gl (interleaved) for 2D and the 3D twin view; self-hosted PMTiles basemap with its administrative-boundary layers removed; India's external boundary drawn only from Survey of India data (DST 2021 guidelines). geoBoundaries geometry is used for computation (centroids, joins), never for display. No Google Photorealistic 3D Tiles (metered billing, terms, boundary conflicts).

## Consequences
Need the SoI boundary file and its licence (open item). Until then, demo maps show district-centroid dot fields without borders.
