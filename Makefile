# PRAVAH task runner. Run from this directory; the data directory sits alongside (../data).
.PHONY: setup data test-fast test evidence evidence-all planner figures

setup:            ## install the locked environment
	uv sync --locked --inexact

data:             ## check ../data/raw against the manifest; download what has a direct URL
	uv run --locked python scripts/fetch_data.py

test-fast:        ## tests that need no raw data
	uv run --locked python -m pytest -q tests/test_smoke.py tests/test_road_assignment.py

test:             ## full test suite (needs ../data)
	uv run --locked python -m pytest -q

evidence:         ## rebuild the gated evidence
	uv run --locked python -m pravah.evidence

evidence-all:     ## adds road graph, assignment, grouped validation and synthetic trials (434.9 s on an arm64 laptop)
	uv run --locked python -m pravah.evidence --all

planner:          ## rebuild the offline corridor planner (outputs/PRAVAH_Planner.html)
	uv run --locked python -m pravah.planner

figures:          ## README figures from existing outputs (no model runs)
	uv run --locked python scripts/make_figures.py
